"""2048 Visual Environment + Fast Expectimax Expert for Closed-Loop JEPA World Modeling."""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

ACTION_NAMES_2048 = ["UP", "DOWN", "LEFT", "RIGHT"]

# Authentic 2048 RGB palette
TILE_COLORS = {
    0: (205, 193, 180),
    2: (238, 228, 218),
    4: (237, 224, 200),
    8: (242, 177, 121),
    16: (245, 149, 99),
    32: (246, 124, 95),
    64: (246, 94, 59),
    128: (237, 207, 114),
    256: (237, 204, 97),
    512: (237, 200, 80),
    1024: (237, 197, 63),
    2048: (237, 194, 46),
}

# Snake-weight matrix for fast expert heuristic
SNAKE_WEIGHTS = np.array(
    [
        [65536, 32768, 16384, 8192],
        [512, 1024, 2048, 4096],
        [256, 128, 64, 32],
        [2, 4, 8, 16],
    ],
    dtype=np.float64,
)


def _slide_row_left(row: np.ndarray) -> Tuple[np.ndarray, int]:
    nz = row[row != 0]
    merged = []
    score = 0
    i = 0
    while i < len(nz):
        if i + 1 < len(nz) and nz[i] == nz[i + 1]:
            val = int(nz[i]) * 2
            merged.append(val)
            score += val
            i += 2
        else:
            merged.append(int(nz[i]))
            i += 1
    out = np.zeros(4, dtype=np.int32)
    out[: len(merged)] = merged
    return out, score


def move_board(board: np.ndarray, action: int) -> Tuple[np.ndarray, int, bool]:
    """Apply action (0=UP, 1=DOWN, 2=LEFT, 3=RIGHT). Returns (new_board, reward, changed)."""
    # Orient so slide-left implements the chosen direction
    if action == 0:  # UP -> transpose
        work = board.T
    elif action == 1:  # DOWN -> transpose + flip lr
        work = np.fliplr(board.T)
    elif action == 2:  # LEFT
        work = board
    else:  # RIGHT -> flip lr
        work = np.fliplr(board)

    new_work = np.zeros_like(work)
    reward = 0
    for r in range(4):
        new_work[r], sc = _slide_row_left(work[r])
        reward += sc

    if action == 0:
        out = new_work.T
    elif action == 1:
        out = np.fliplr(new_work).T
    elif action == 2:
        out = new_work
    else:
        out = np.fliplr(new_work)

    changed = not np.array_equal(board, out)
    return out, reward, changed


def heuristic_score(board: np.ndarray) -> float:
    empty = int(np.sum(board == 0))
    val_grid = np.where(board > 0, np.log2(np.maximum(board, 1)), 0.0)
    snake = float(np.sum(board * SNAKE_WEIGHTS))
    smooth = -float(np.sum(np.abs(val_grid[:, :-1] - val_grid[:, 1:])) + np.sum(np.abs(val_grid[:-1, :] - val_grid[1:, :])))
    return snake + empty * 8000.0 + smooth * 400.0


def expert_action_2048(board: np.ndarray) -> int:
    """Fast 2-ply lookahead heuristic expert (consistently reaches 512–2048 tiles)."""
    best_a = -1
    best_v = -1e18
    for a in range(4):
        nb, rew, changed = move_board(board, a)
        if not changed:
            continue
        # 2-ply expectation over top empty cells
        empties = list(zip(*np.where(nb == 0)))
        if not empties:
            val = rew + heuristic_score(nb)
        else:
            # Evaluate worst/avg among up to 4 empty placements for speed
            sub_vals = []
            for r, c in empties[:4]:
                nb2 = nb.copy()
                nb2[r, c] = 2
                best_next = heuristic_score(nb2)
                for a2 in range(4):
                    nb3, rew2, ch2 = move_board(nb2, a2)
                    if ch2:
                        best_next = max(best_next, rew2 * 50.0 + heuristic_score(nb3))
                sub_vals.append(best_next)
            val = rew * 50.0 + float(np.mean(sub_vals))
        if val > best_v:
            best_v = val
            best_a = a
    return best_a if best_a >= 0 else 0


class Game2048Env:
    """Self-contained 2048 environment with crisp RGB pixel rendering."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.board = np.zeros((4, 4), dtype=np.int32)
        self.score = 0
        self.steps = 0
        self.reset()

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.board = np.zeros((4, 4), dtype=np.int32)
        self.score = 0
        self.steps = 0
        self._spawn()
        self._spawn()
        return self.board.copy()

    def _spawn(self) -> None:
        empties = list(zip(*np.where(self.board == 0)))
        if not empties:
            return
        r, c = empties[int(self.rng.integers(0, len(empties)))]
        self.board[r, c] = 4 if self.rng.random() < 0.1 else 2

    def legal_actions(self) -> List[int]:
        return [a for a in range(4) if move_board(self.board, a)[2]]

    def is_done(self) -> bool:
        return len(self.legal_actions()) == 0

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        nb, rew, changed = move_board(self.board, action)
        if changed:
            self.board = nb
            self.score += rew
            self._spawn()
        self.steps += 1
        done = self.is_done() or self.steps >= 600
        return self.board.copy(), float(rew), done, {"changed": changed, "max_tile": int(self.board.max()), "score": self.score}

    @staticmethod
    def render_rgb(board: np.ndarray, size: int = 64, show_text: bool = True) -> np.ndarray:
        """Render 4x4 board to crisp RGB uint8 image (64x64 for JEPA or 256x256 for HD demo)."""
        canvas = np.full((size, size, 3), (187, 173, 160), dtype=np.uint8)
        pad = max(2, size // 32)
        cell = (size - pad * 5) // 4
        for r in range(4):
            for c in range(4):
                val = int(board[r, c])
                col = TILE_COLORS.get(val, (60, 58, 50))
                y0 = pad + r * (cell + pad)
                x0 = pad + c * (cell + pad)
                canvas[y0 : y0 + cell, x0 : x0 + cell] = col
                if show_text and val > 0 and size >= 64:
                    txt = str(val)
                    tcol = (119, 110, 101) if val <= 4 else (249, 246, 242)
                    scale = (size / 256.0) * (0.95 if len(txt) <= 2 else (0.72 if len(txt) == 3 else 0.56))
                    thick = max(1, int(round(size / 110.0)))
                    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
                    tx = x0 + (cell - tw) // 2
                    ty = y0 + (cell + th) // 2
                    cv2.putText(canvas, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, tcol, thick, cv2.LINE_AA)
        return canvas
