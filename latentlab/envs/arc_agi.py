"""Real Official ARC-AGI Interactive Visual World Environment for JEPA Multi-Step Latent Planning.

Loads official fchollet/ARC-AGI training (400) & evaluation (400) grids (strict zero-overlap split!)
and turns them into an interactive ARC-AGI-3-style multi-step visual transformation world
controlled purely from 64x64 RGB pixels in the iconic 10-color ARC-AGI palette.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

# Official ARC-AGI 10-color palette (RGB)
ARC_PALETTE = np.array(
    [
        [15, 18, 26],     # 0: dark background (slightly lifted for sleek UI contrast)
        [0, 116, 217],    # 1: blue
        [255, 65, 54],    # 2: red
        [46, 204, 64],    # 3: green
        [255, 220, 0],    # 4: yellow
        [170, 170, 170],  # 5: grey
        [240, 18, 190],   # 6: magenta
        [255, 133, 27],   # 7: orange
        [127, 219, 255],  # 8: cyan
        [135, 12, 37],    # 9: maroon
    ],
    dtype=np.uint8,
)

ARC_ACTION_NAMES = [
    "ROT90",
    "FLIP_H",
    "FLIP_V",
    "SHIFT_U",
    "SHIFT_D",
    "SHIFT_L",
    "SHIFT_R",
    "GRAV_D",
    "GRAV_R",
    "RECOLOR",
    "OUTLINE",
    "MIRROR_X",
]


def _gravity_down(g: np.ndarray) -> np.ndarray:
    out = np.zeros_like(g)
    h, w = g.shape
    for c in range(w):
        nz = g[:, c][g[:, c] != 0]
        if len(nz) > 0:
            out[h - len(nz) :, c] = nz
    return out


def _gravity_right(g: np.ndarray) -> np.ndarray:
    out = np.zeros_like(g)
    h, w = g.shape
    for r in range(h):
        nz = g[r, :][g[r, :] != 0]
        if len(nz) > 0:
            out[r, w - len(nz) :] = nz
    return out


def _recolor(g: np.ndarray) -> np.ndarray:
    # Deterministic cyclic shift of non-zero ARC object colors (1..9 -> 2..9,1)
    return np.where(g > 0, (g % 9) + 1, 0).astype(np.int32)


def _outline(g: np.ndarray) -> np.ndarray:
    # Hollow interior cells of solid objects (classic ARC topological op)
    h, w = g.shape
    out = g.copy()
    for r in range(1, h - 1):
        for c in range(1, w - 1):
            v = g[r, c]
            if v > 0 and g[r - 1, c] == v and g[r + 1, c] == v and g[r, c - 1] == v and g[r, c + 1] == v:
                out[r, c] = 0
    return out


def _mirror_x(g: np.ndarray) -> np.ndarray:
    # Reflect left half onto right half (classic ARC symmetry completion)
    w = g.shape[1]
    out = g.copy()
    half = w // 2
    out[:, w - half :] = np.fliplr(out[:, :half])
    return out


def apply_arc_primitive(grid: np.ndarray, action: int) -> np.ndarray:
    """Apply one of 12 compositional ARC-AGI spatial/color primitives to an NxN grid."""
    if action == 0:
        return np.rot90(grid, k=1).copy()
    elif action == 1:
        return np.fliplr(grid).copy()
    elif action == 2:
        return np.flipud(grid).copy()
    elif action == 3:
        return np.roll(grid, shift=-1, axis=0)
    elif action == 4:
        return np.roll(grid, shift=1, axis=0)
    elif action == 5:
        return np.roll(grid, shift=-1, axis=1)
    elif action == 6:
        return np.roll(grid, shift=1, axis=1)
    elif action == 7:
        return _gravity_down(grid)
    elif action == 8:
        return _gravity_right(grid)
    elif action == 9:
        return _recolor(grid)
    elif action == 10:
        return _outline(grid)
    else:
        return _mirror_x(grid)


def load_arc_grids(arc_root: str | Path, split: str = "training", grid_size: int = 10) -> List[Tuple[str, np.ndarray]]:
    """Load real official ARC-AGI grids, normalized cleanly onto a grid_size x grid_size canvas."""
    folder = Path(arc_root) / "data" / split
    grids: List[Tuple[str, np.ndarray]] = []
    for p in sorted(folder.glob("*.json")):
        data = json.loads(p.read_text())
        for pair_idx, pair in enumerate(data.get("train", []) + data.get("test", [])):
            raw = np.asarray(pair["input"], dtype=np.int32)
            h, w = raw.shape
            if h < 3 or w < 3 or h > 16 or w > 16:
                continue
            # Center-pad or crop cleanly to grid_size x grid_size (10x10)
            canvas = np.zeros((grid_size, grid_size), dtype=np.int32)
            ch, cw = min(h, grid_size), min(w, grid_size)
            y0 = (grid_size - ch) // 2
            x0 = (grid_size - cw) // 2
            canvas[y0 : y0 + ch, x0 : x0 + cw] = raw[:ch, :cw]
            # Require visually non-trivial grids (>= 4 colored cells and <= 90% filled)
            nz = int(np.sum(canvas > 0))
            if 4 <= nz <= int(0.88 * grid_size * grid_size):
                grids.append((f"{p.stem}_{pair_idx}", canvas))
    return grids


def _builtin_fallback_arc_grids(grid_size: int = 10) -> List[Tuple[str, np.ndarray]]:
    """Deterministic canonical 10x10 grids used when `./data_cache/arc_agi` has not been cloned yet."""
    rng = np.random.default_rng(202608)
    grids: List[Tuple[str, np.ndarray]] = []
    for idx in range(16):
        g = np.zeros((grid_size, grid_size), dtype=np.int32)
        c1, c2, c3 = int(1 + (idx % 9)), int(1 + ((idx + 3) % 9)), int(1 + ((idx + 6) % 9))
        r0, k0 = int(rng.integers(1, 4)), int(rng.integers(1, 4))
        # Asymmetric L-motif + accent pixel + corner beacon (non-degenerate under all 12 DSL ops)
        g[r0 : r0 + 4, k0] = c1
        g[r0 + 3, k0 : k0 + 3] = c1
        g[r0 + 1, k0 + 2] = c2
        g[min(grid_size - 2, r0 + 5), min(grid_size - 2, k0 + 4)] = c3
        grids.append((f"builtin_arc_{idx:02d}", g))
    return grids


class ARCWorldEnv:
    """Interactive Multi-Step ARC-AGI Visual Reasoning Environment."""

    def __init__(
        self,
        arc_root: str | Path = "./data_cache/arc_agi",
        split: str = "training",
        grid_size: int = 10,
        seed: int = 0,
    ) -> None:
        self.grid_size = grid_size
        self.grids = load_arc_grids(arc_root, split=split, grid_size=grid_size)
        self.using_fallback_grids = False
        if not self.grids:
            self.grids = _builtin_fallback_arc_grids(grid_size=grid_size)
            self.using_fallback_grids = True
        self.rng = np.random.default_rng(seed)
        self.curr = np.zeros((grid_size, grid_size), dtype=np.int32)
        self.goal = np.zeros((grid_size, grid_size), dtype=np.int32)
        self.program: List[int] = []
        self.task_id = ""
        self.reset(depth=2)

    def reset(self, depth: int = 3, grid_idx: int | None = None) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        """Sample a real official ARC-AGI grid and construct a non-trivial `depth`-step target."""
        for _ in range(30):
            idx = int(self.rng.integers(0, len(self.grids))) if grid_idx is None else (grid_idx % len(self.grids))
            tid, start = self.grids[idx]
            cur = start.copy()
            prog = []
            for _ in range(depth):
                # Pick an action that visibly modifies the grid
                cands = list(range(len(ARC_ACTION_NAMES)))
                self.rng.shuffle(cands)
                chosen = cands[0]
                for a in cands:
                    nxt = apply_arc_primitive(cur, a)
                    if not np.array_equal(nxt, cur):
                        chosen = a
                        cur = nxt
                        break
                prog.append(chosen)
            if not np.array_equal(cur, start):
                self.task_id = tid
                self.curr = start.copy()
                self.goal = cur.copy()
                self.program = prog
                return self.curr.copy(), self.goal.copy(), list(prog)
        self.curr = start.copy()
        self.goal = cur.copy()
        self.program = prog
        return self.curr.copy(), self.goal.copy(), list(prog)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        self.curr = apply_arc_primitive(self.curr, action)
        solved = bool(np.array_equal(self.curr, self.goal))
        cell_acc = float(np.mean(self.curr == self.goal))
        return self.curr.copy(), (1.0 if solved else cell_acc * 0.2), solved

    @staticmethod
    def render_rgb(grid: np.ndarray, size: int = 64, draw_gridlines: bool = True) -> np.ndarray:
        """Render 10x10 ARC grid in the official 10-color ARC-AGI palette."""
        n = grid.shape[0]
        raw = ARC_PALETTE[np.clip(grid, 0, 9)]  # (N, N, 3)
        img = cv2.resize(raw, (size, size), interpolation=cv2.INTER_NEAREST)
        if draw_gridlines and size >= 64:
            step = size / n
            for i in range(1, n):
                p = int(round(i * step))
                img[p : p + 1, :, :] = (42, 48, 62)
                img[:, p : p + 1, :] = (42, 48, 62)
        return img
