"""3D Perspective Raycast & POMDP Dungeon Environments (`Tier 2: Sim-Simple` & `Tier 3: Sim-Hard`).

High-resolution textured 3D perspective raycasted first-person gaming environments with
depth-shaded stone masonry, floor/ceiling perspective projection, dynamic hazards, and POMDP
multi-stage subgoals:

  - Tier 2 (`Sim-Simple`):
      `VoxelArenaSimple3DEnv`   : 3D columned stone arena with glowing emerald shrine navigation
  - Tier 3 (`Sim-Hard`):
      `DungeonKeyLavaHard3DEnv` : Multi-room L-corridor 3D dungeon where the Exit Shrine is locked
                                  behind an Iron Gate; agent must explore out-of-sight rooms to
                                  fetch the Golden Key, avoid glowing Lava Pits, dodge a moving
                                  Crimson Patrol Sentinel (POMDP memory!), unlock the Iron Gate,
                                  and reach the Emerald Shrine.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from latentlab.envs.pusht import ContinuousStepResult

EMPTY = 0
WALL = 1
GATE_LOCKED = 2
LAVA_PIT = 3
SHRINE_GOAL = 4


class _PerspectiveDungeon3DBase:
    """Fast vectorized column-DDA 3D perspective renderer with brick textures, sprites & HUD."""

    action_dim = 3  # [turn_rate, forward_vel, strafe_vel] in [-1, 1]

    def __init__(self, map_grid: np.ndarray, max_steps: int, obs_size: int = 64, seed: int = 0) -> None:
        self.base_grid = map_grid.copy()
        self.grid = map_grid.copy()
        self.H_map, self.W_map = map_grid.shape
        self.max_steps = max_steps
        self.obs_size = obs_size
        self.rng = np.random.default_rng(seed)
        self.px = 1.5
        self.py = 1.5
        self.yaw = 0.0
        self.has_key = False
        self.key_pos: Optional[Tuple[float, float]] = None
        self.sentinel_pos: Optional[Tuple[float, float]] = None
        self.sentinel_phase = 0.0
        self.shrine_pos: Tuple[float, float] = (7.5, 7.5)
        self.gate_cell: Optional[Tuple[int, int]] = None
        self.steps = 0
        self.reached_shrine = False
        self.died = False
        self.gate_opened = False

    def _is_blocked(self, x: float, y: float) -> bool:
        gx, gy = int(x), int(y)
        if not (0 <= gy < self.H_map and 0 <= gx < self.W_map):
            return True
        return int(self.grid[gy, gx]) in (WALL, GATE_LOCKED)

    def _move_body(self, dx: float, dy: float) -> None:
        r = 0.22
        nx = self.px + dx
        if not (
            self._is_blocked(nx - r, self.py - r)
            or self._is_blocked(nx + r, self.py - r)
            or self._is_blocked(nx - r, self.py + r)
            or self._is_blocked(nx + r, self.py + r)
        ):
            self.px = nx
        ny = self.py + dy
        if not (
            self._is_blocked(self.px - r, ny - r)
            or self._is_blocked(self.px + r, ny - r)
            or self._is_blocked(self.px - r, ny + r)
            or self._is_blocked(self.px + r, ny + r)
        ):
            self.py = ny

    def _bfs_next_waypoint(self, target_xy: Tuple[float, float], avoid_sentinel: bool = True) -> Tuple[float, float]:
        sc = (int(self.py), int(self.px))
        tc = (int(target_xy[1]), int(target_xy[0]))
        if sc == tc:
            return target_xy
        q = deque([sc])
        parent: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {sc: None}
        s_cell = (int(self.sentinel_pos[1]), int(self.sentinel_pos[0])) if (avoid_sentinel and self.sentinel_pos is not None) else (-9, -9)
        while q:
            cy, cx = q.popleft()
            if (cy, cx) == tc:
                break
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < self.H_map and 0 <= nx < self.W_map and (ny, nx) not in parent:
                    cell_t = int(self.grid[ny, nx])
                    if cell_t in (WALL, LAVA_PIT):
                        continue
                    if cell_t == GATE_LOCKED and not self.has_key:
                        continue
                    if (ny, nx) == s_cell and (ny, nx) != tc:
                        continue
                    parent[(ny, nx)] = (cy, cx)
                    q.append((ny, nx))
        if tc not in parent:
            return target_xy
        cur = tc
        while parent[cur] is not None and parent[cur] != sc:
            cur = parent[cur]  # type: ignore[assignment]
        return (cur[1] + 0.5, cur[0] + 0.5)

    def render_rgb(self, size: Optional[int] = None) -> np.ndarray:
        sz = size or self.obs_size
        W = max(64, min(160, sz))
        H = W
        img = np.zeros((H, W, 3), dtype=np.uint8)

        # Shaded perspective ceiling & stone floor gradient
        half = H // 2
        ys_ceil = np.linspace(1.0, 0.25, half, dtype=np.float32)[:, None]
        img[:half, :, 0] = (24 * ys_ceil).astype(np.uint8)
        img[:half, :, 1] = (30 * ys_ceil).astype(np.uint8)
        img[:half, :, 2] = (46 * ys_ceil).astype(np.uint8)

        ys_flr = np.linspace(0.25, 1.0, H - half, dtype=np.float32)[:, None]
        img[half:, :, 0] = (54 * ys_flr).astype(np.uint8)
        img[half:, :, 1] = (58 * ys_flr).astype(np.uint8)
        img[half:, :, 2] = (66 * ys_flr).astype(np.uint8)

        fov = 1.08
        z_buf = np.full(W, 30.0, dtype=np.float32)

        for col in range(W):
            cam_x = (2.0 * col / float(W) - 1.0) * math.tan(fov * 0.5)
            ray_a = self.yaw + math.atan(cam_x)
            rdx, rdy = math.cos(ray_a), math.sin(ray_a)

            mx, my = int(self.px), int(self.py)
            ddx = abs(1.0 / rdx) if abs(rdx) > 1e-6 else 1e6
            ddy = abs(1.0 / rdy) if abs(rdy) > 1e-6 else 1e6
            if rdx < 0:
                step_x, sdx = -1, (self.px - mx) * ddx
            else:
                step_x, sdx = 1, (mx + 1.0 - self.px) * ddx
            if rdy < 0:
                step_y, sdy = -1, (self.py - my) * ddy
            else:
                step_y, sdy = 1, (my + 1.0 - self.py) * ddy

            hit_blk = WALL
            side = 0
            lava_floor_y: Optional[int] = None
            for _ in range(24):
                if sdx < sdy:
                    sdx += ddx
                    mx += step_x
                    side = 0
                else:
                    sdy += ddy
                    my += step_y
                    side = 1
                if not (0 <= my < self.H_map and 0 <= mx < self.W_map):
                    hit_blk = WALL
                    break
                b = int(self.grid[my, mx])
                if b == LAVA_PIT and lava_floor_y is None:
                    d_lv = max(0.25, (sdx - ddx) if side == 0 else (sdy - ddy))
                    perp_lv = d_lv * math.cos(ray_a - self.yaw)
                    lava_floor_y = min(H - 1, half + int(H / (2.0 * max(0.25, perp_lv))))
                if b in (WALL, GATE_LOCKED):
                    hit_blk = b
                    break

            raw_d = (sdx - ddx) if side == 0 else (sdy - ddy)
            perp_d = max(0.18, raw_d * math.cos(ray_a - self.yaw))
            z_buf[col] = perp_d
            wall_h = int(H / perp_d)
            y0 = max(0, half - wall_h // 2)
            y1 = min(H, half + wall_h // 2)

            hit_u = (self.py + raw_d * rdy) if side == 0 else (self.px + raw_d * rdx)
            hit_u -= math.floor(hit_u)
            shade = (0.82 if side == 1 else 1.0) / (1.0 + 0.14 * perp_d)

            if hit_blk == GATE_LOCKED:
                # Iron bars: alternating dark steel bars and see-through tint
                is_bar = (int(hit_u * 6.0) % 2) == 0
                base = np.array([185, 130, 42] if is_bar else [48, 56, 72], dtype=np.float32)
            else:
                # Procedural stone masonry mortar lines
                mortar = (hit_u < 0.07) or (abs(hit_u - 0.5) < 0.04)
                base = np.array([76, 84, 98] if mortar else [128, 138, 156], dtype=np.float32)

            col_rgb = np.clip(base * shade, 12, 250).astype(np.uint8)
            img[y0:y1, col] = col_rgb
            if y1 > y0 + 6:
                mid_m = (y0 + y1) // 2
                img[max(y0, mid_m - 1) : min(y1, mid_m + 1), col] = (col_rgb * 0.65).astype(np.uint8)

            if lava_floor_y is not None and lava_floor_y >= y1:
                y_lv1 = min(H, lava_floor_y + max(3, H // 10))
                img[max(y1, lava_floor_y - 2) : y_lv1, col] = np.array([242, 84, 24], dtype=np.uint8)

        # Render 3D billboard sprites (Shrine, Golden Key, Crimson Patrol Sentinel) depth-sorted!
        sprites: List[Tuple[float, float, Tuple[int, int, int], float]] = [
            (self.shrine_pos[0], self.shrine_pos[1], (34, 214, 112), 0.58),
        ]
        if (not self.has_key) and self.key_pos is not None:
            sprites.append((self.key_pos[0], self.key_pos[1], (250, 204, 21), 0.42))
        if self.sentinel_pos is not None:
            sprites.append((self.sentinel_pos[0], self.sentinel_pos[1], (235, 44, 52), 0.54))

        dir_x, dir_y = math.cos(self.yaw), math.sin(self.yaw)
        plane_len = math.tan(fov * 0.5)
        pl_x, pl_y = -dir_y * plane_len, dir_x * plane_len
        inv_det = 1.0 / (pl_x * dir_y - dir_x * pl_y + 1e-8)

        sp_proj = []
        for sx, sy, scol, sscale in sprites:
            rx, ry = sx - self.px, sy - self.py
            tz = inv_det * (-pl_y * rx + pl_x * ry)
            tx = inv_det * (dir_y * rx - dir_x * ry)
            if tz > 0.22:
                sp_proj.append((tz, tx, scol, sscale))
        sp_proj.sort(key=lambda z: -z[0])

        for tz, tx, scol, sscale in sp_proj:
            scr_x = int((W / 2.0) * (1.0 + tx / tz))
            sp_h = max(4, int(H / tz * sscale))
            sp_w = max(4, int(sp_h * 0.75))
            y0 = max(2, half - sp_h // 2 + int(H / tz * (0.22 * (1.0 - sscale))))
            y1 = min(H - 2, y0 + sp_h)
            x0 = max(0, scr_x - sp_w // 2)
            x1 = min(W, scr_x + sp_w // 2)
            for cx_i in range(x0, x1):
                if tz < z_buf[cx_i]:
                    img[y0:y1, cx_i] = np.array(scol, dtype=np.uint8)
                    if cx_i in (x0, x1 - 1):
                        img[y0:y1, cx_i] = (np.array(scol, dtype=np.float32) * 0.55).astype(np.uint8)

        # Compact top-left Key HUD indicator + top-right mini-map inset so belief/state is crisp!
        mm = max(14, W // 4)
        mini = np.full((mm, mm, 3), 24, dtype=np.uint8)
        for mr in range(self.H_map):
            for mc in range(self.W_map):
                r0, r1 = int(mr * mm / self.H_map), max(int(mr * mm / self.H_map) + 1, int((mr + 1) * mm / self.H_map))
                c0, c1 = int(mc * mm / self.W_map), max(int(mc * mm / self.W_map) + 1, int((mc + 1) * mm / self.W_map))
                b = int(self.grid[mr, mc])
                if b == WALL:
                    mini[r0:r1, c0:c1] = (110, 120, 136)
                elif b == GATE_LOCKED:
                    mini[r0:r1, c0:c1] = (217, 146, 36)
                elif b == LAVA_PIT:
                    mini[r0:r1, c0:c1] = (232, 72, 28)
                elif b == SHRINE_GOAL:
                    mini[r0:r1, c0:c1] = (34, 205, 102)
        if (not self.has_key) and self.key_pos is not None:
            kx = min(mm - 1, max(0, int(self.key_pos[0] / self.W_map * mm)))
            ky = min(mm - 1, max(0, int(self.key_pos[1] / self.H_map * mm)))
            mini[max(0, ky - 1) : min(mm, ky + 1), max(0, kx - 1) : min(mm, kx + 1)] = (250, 204, 21)
        if self.sentinel_pos is not None:
            ex = min(mm - 1, max(0, int(self.sentinel_pos[0] / self.W_map * mm)))
            ey = min(mm - 1, max(0, int(self.sentinel_pos[1] / self.H_map * mm)))
            mini[max(0, ey - 1) : min(mm, ey + 1), max(0, ex - 1) : min(mm, ex + 1)] = (238, 48, 48)
        ax = min(mm - 1, max(0, int(self.px / self.W_map * mm)))
        ay = min(mm - 1, max(0, int(self.py / self.H_map * mm)))
        mini[max(0, ay - 1) : min(mm, ay + 1), max(0, ax - 1) : min(mm, ax + 1)] = (56, 189, 248)
        img[2 : 2 + mm, W - mm - 2 : W - 2] = mini

        if self.has_key:
            cv2.rectangle(img, (3, 3), (13, 11), (250, 204, 21), -1)

        if sz != W:
            img = cv2.resize(img, (sz, sz), interpolation=cv2.INTER_AREA if sz < W else cv2.INTER_LINEAR)
        return img


class VoxelArenaSimple3DEnv(_PerspectiveDungeon3DBase):
    """Tier 2 (`Sim-Simple`): 3D Perspective Pillared Arena Beacon Navigation."""

    def __init__(self, max_steps: int = 45, obs_size: int = 64, seed: int = 0) -> None:
        m = np.zeros((8, 8), dtype=np.int32)
        m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = WALL
        m[3, 3] = m[4, 4] = WALL
        super().__init__(map_grid=m, max_steps=max_steps, obs_size=obs_size, seed=seed)
        self.reset(seed=seed)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.grid = self.base_grid.copy()
        self.px = float(self.rng.uniform(1.35, 2.35))
        self.py = float(self.rng.uniform(1.35, 2.35))
        self.shrine_pos = (6.3, 6.3)
        self.grid[6, 6] = SHRINE_GOAL
        self.yaw = float(self.rng.uniform(-0.8, 1.4))
        self.has_key = True
        self.key_pos = None
        self.sentinel_pos = None
        self.steps = 0
        self.reached_shrine = False
        self.died = False
        return self.render_rgb(self.obs_size)

    def render_goal_rgb(self, size: Optional[int] = None) -> np.ndarray:
        saved = (self.px, self.py, self.yaw)
        self.px, self.py = self.shrine_pos[0] - 0.55, self.shrine_pos[1] - 0.55
        self.yaw = math.atan2(self.shrine_pos[1] - self.py, self.shrine_pos[0] - self.px)
        im = self.render_rgb(size or self.obs_size)
        self.px, self.py, self.yaw = saved
        return im

    def state_vector(self) -> np.ndarray:
        return np.array(
            [
                self.px / self.W_map,
                self.py / self.H_map,
                math.cos(self.yaw),
                math.sin(self.yaw),
                self.shrine_pos[0] / self.W_map,
                self.shrine_pos[1] / self.H_map,
            ],
            dtype=np.float32,
        )

    def step(self, action: np.ndarray) -> ContinuousStepResult:
        a = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -1.0, 1.0)
        prev_d = math.hypot(self.px - self.shrine_pos[0], self.py - self.shrine_pos[1])
        self.yaw = (self.yaw + float(a[0]) * 0.42) % (2.0 * math.pi)
        fwd = float(a[1]) * 0.34
        stf = float(a[2]) * 0.20 if a.shape[0] >= 3 else 0.0
        dx = math.cos(self.yaw) * fwd - math.sin(self.yaw) * stf
        dy = math.sin(self.yaw) * fwd + math.cos(self.yaw) * stf
        self._move_body(dx, dy)
        self.steps += 1
        cur_d = math.hypot(self.px - self.shrine_pos[0], self.py - self.shrine_pos[1])
        reward = 0.8 * (prev_d - cur_d) - 0.02
        if cur_d < 0.65:
            self.reached_shrine = True
            reward += 4.5
        done = self.reached_shrine or (self.steps >= self.max_steps)
        return ContinuousStepResult(
            obs_rgb=self.render_rgb(self.obs_size),
            reward=float(reward),
            done=done,
            info={"success": self.reached_shrine, "crashed": False},
        )

    def heuristic_expert_action(self) -> np.ndarray:
        wp = self._bfs_next_waypoint(self.shrine_pos, avoid_sentinel=False)
        ang = math.atan2(wp[1] - self.py, wp[0] - self.px)
        diff = (ang - self.yaw + math.pi) % (2.0 * math.pi) - math.pi
        turn = float(np.clip(diff / 0.42, -1.0, 1.0))
        fwd = 1.0 if abs(diff) < 0.55 else 0.25
        return np.array([turn, fwd, 0.0], dtype=np.float32)


class DungeonKeyLavaHard3DEnv(_PerspectiveDungeon3DBase):
    """Tier 3 (`Sim-Hard`): 3D Key-Gate-Lava-Sentinel POMDP Dungeon (`max_steps=80`).

    Layout (9x9 stone dungeon):
      - Upper-left spawn hall -> South L-alcove hides the **Golden Key** behind an occluding wall
      - Central gallery has glowing **Lava Pits** and a **Moving Crimson Patrol Sentinel**
      - East vault is sealed by a **Locked Iron Gate** (`grid[4, 6] == GATE_LOCKED`) guarding the Shrine!
    """

    def __init__(self, max_steps: int = 80, obs_size: int = 64, enable_sentinel: bool = True, seed: int = 0) -> None:
        m = np.array(
            [
                [1, 1, 1, 1, 1, 1, 1, 1, 1],
                [1, 0, 0, 0, 1, 0, 1, 0, 1],
                [1, 0, 0, 0, 0, 0, 1, 0, 1],
                [1, 1, 1, 0, 3, 0, 1, 0, 1],
                [1, 0, 0, 0, 0, 0, 2, 0, 1],
                [1, 0, 1, 0, 3, 0, 1, 0, 1],
                [1, 0, 1, 0, 0, 0, 1, 4, 1],
                [1, 0, 1, 1, 0, 0, 1, 0, 1],
                [1, 1, 1, 1, 1, 1, 1, 1, 1],
            ],
            dtype=np.int32,
        )
        self.enable_sentinel = enable_sentinel
        super().__init__(map_grid=m, max_steps=max_steps, obs_size=obs_size, seed=seed)
        self.reset(seed=seed)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.grid = self.base_grid.copy()
        self.px = float(self.rng.uniform(1.35, 2.35))
        self.py = float(self.rng.uniform(1.35, 2.25))
        self.yaw = float(self.rng.uniform(-0.5, 1.2))
        self.has_key = False
        self.gate_opened = False
        self.key_pos = (1.5, 7.4)
        self.gate_cell = (4, 6)
        self.shrine_pos = (7.5, 6.5)
        self.sentinel_phase = float(self.rng.uniform(0.0, 2.0 * math.pi))
        self._update_sentinel()
        self.steps = 0
        self.reached_shrine = False
        self.died = False
        return self.render_rgb(self.obs_size)

    def _update_sentinel(self) -> None:
        if not self.enable_sentinel:
            self.sentinel_pos = None
            return
        # Patrols North-South along column x=5.4 between y=1.6 and y=7.3
        sy = 4.45 + 2.65 * math.sin(self.sentinel_phase)
        self.sentinel_pos = (5.45, sy)

    def render_goal_rgb(self, size: Optional[int] = None) -> np.ndarray:
        saved = (self.px, self.py, self.yaw, self.has_key, self.grid.copy())
        self.has_key = True
        self.grid[4, 6] = EMPTY
        self.px, self.py = 7.5, 5.3
        self.yaw = math.pi * 0.5
        im = self.render_rgb(size or self.obs_size)
        self.px, self.py, self.yaw, self.has_key = saved[0], saved[1], saved[2], saved[3]
        self.grid = saved[4]
        return im

    def state_vector(self) -> np.ndarray:
        sx = (self.sentinel_pos[0] / self.W_map) if self.sentinel_pos is not None else 0.0
        sy = (self.sentinel_pos[1] / self.H_map) if self.sentinel_pos is not None else 0.0
        return np.array(
            [
                self.px / self.W_map,
                self.py / self.H_map,
                math.cos(self.yaw),
                math.sin(self.yaw),
                float(self.has_key),
                float(self.gate_opened),
                sx,
                sy,
            ],
            dtype=np.float32,
        )

    def step(self, action: np.ndarray) -> ContinuousStepResult:
        a = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -1.0, 1.0)
        cur_sub = self.key_pos if (not self.has_key and self.key_pos is not None) else self.shrine_pos
        prev_d = math.hypot(self.px - cur_sub[0], self.py - cur_sub[1])

        self.yaw = (self.yaw + float(a[0]) * 0.44) % (2.0 * math.pi)
        fwd = float(a[1]) * 0.35
        stf = float(a[2]) * 0.22 if a.shape[0] >= 3 else 0.0
        dx = math.cos(self.yaw) * fwd - math.sin(self.yaw) * stf
        dy = math.sin(self.yaw) * fwd + math.cos(self.yaw) * stf
        self._move_body(dx, dy)

        self.steps += 1
        self.sentinel_phase += 0.26
        self._update_sentinel()

        reward = -0.02
        new_d = math.hypot(self.px - cur_sub[0], self.py - cur_sub[1])
        reward += 0.45 * (prev_d - new_d)

        # 1. Pick up Golden Key
        if (not self.has_key) and self.key_pos is not None:
            if math.hypot(self.px - self.key_pos[0], self.py - self.key_pos[1]) < 0.65:
                self.has_key = True
                reward += 2.2

        # 2. Unlock Iron Gate automatically when approaching with Golden Key
        if self.has_key and (not self.gate_opened) and self.gate_cell is not None:
            gy, gx = self.gate_cell
            if math.hypot(self.px - (gx + 0.5), self.py - (gy + 0.5)) < 1.15:
                self.grid[gy, gx] = EMPTY
                self.gate_opened = True
                reward += 2.0

        # 3. Check Lava Pit or Crimson Patrol Sentinel collision!
        if int(self.grid[int(self.py), int(self.px)]) == LAVA_PIT:
            self.died = True
            reward -= 4.5
        if self.sentinel_pos is not None and math.hypot(self.px - self.sentinel_pos[0], self.py - self.sentinel_pos[1]) < 0.52:
            self.died = True
            reward -= 4.5

        # 4. Reach Emerald Shrine
        if (not self.died) and math.hypot(self.px - self.shrine_pos[0], self.py - self.shrine_pos[1]) < 0.68:
            self.reached_shrine = True
            reward += 5.5

        done = self.reached_shrine or self.died or (self.steps >= self.max_steps)
        return ContinuousStepResult(
            obs_rgb=self.render_rgb(self.obs_size),
            reward=float(reward),
            done=done,
            info={
                "success": bool(self.reached_shrine and not self.died),
                "crashed": bool(self.died),
                "has_key": bool(self.has_key),
                "gate_opened": bool(self.gate_opened),
            },
        )

    def heuristic_expert_action(self) -> np.ndarray:
        target = self.key_pos if (not self.has_key and self.key_pos is not None) else (
            (6.5, 4.5) if not self.gate_opened else self.shrine_pos
        )
        # Wait before x=5.4 sentinel corridor if sentinel is passing near y=4.5
        if self.has_key and (not self.gate_opened) and self.sentinel_pos is not None:
            if 3.3 <= self.px <= 5.1 and abs(self.sentinel_pos[1] - 4.5) < 1.35:
                return np.array([0.0, -0.15, 0.0], dtype=np.float32)
        wp = self._bfs_next_waypoint(target, avoid_sentinel=True)
        ang = math.atan2(wp[1] - self.py, wp[0] - self.px)
        diff = (ang - self.yaw + math.pi) % (2.0 * math.pi) - math.pi
        turn = float(np.clip(diff / 0.44, -1.0, 1.0))
        fwd = 1.0 if abs(diff) < 0.52 else 0.20
        return np.array([turn, fwd, 0.0], dtype=np.float32)
