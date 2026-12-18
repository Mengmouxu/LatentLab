"""Pure-Python 3D First-Person Raycasted Voxel Minecraft-Lite World (`MiniCraft3DEnv`).

Zero JVM / external binaries required — runs at 400+ FPS on CPU so anyone can train,
evaluate, and visualize 3D First-Person Minecraft JEPA World Models out-of-the-box!

World Elements:
  - Block 1: Bedrock / Stone Wall (chunk boundary + terrain pillars)
  - Block 2: Oak Tree Trunk & Leaf Canopy (mineable wood, +1.0 reward)
  - Block 3: Diamond Ore Vein (rare cyan-speckled stone, +3.0 reward!)
  - Block 4: Lava Pool (floor hazard, -1.5 penalty + pushback)

Actions (8 core Minecraft actions mapped 1-to-1 with `MinecraftActionCodec`):
  0: TURN_LEFT (-18 deg)   1: TURN_RIGHT (+18 deg)   2: MOVE_FORWARD
  3: STRAFE_LEFT           4: STRAFE_RIGHT           5: CHOP_ATTACK (mine block in crosshair!)
  6: SPRINT_FORWARD        7: MOVE_BACK
"""

from __future__ import annotations

import math
from collections import deque
from typing import Optional, Tuple

import cv2
import numpy as np

from latentlab.adapters.game_sdk import BaseGameEnv, GameStepResult
from latentlab.adapters.minecraft import MC_CORE_8_ACTIONS

AIR = 0
STONE = 1
WOOD = 2
DIAMOND = 3
LAVA = 4


class MiniCraft3DEnv(BaseGameEnv):
    """3D First-Person DDA-Raycasted Voxel Minecraft-Lite Environment."""

    name = "minicraft3d"
    action_names = list(MC_CORE_8_ACTIONS)

    def __init__(self, map_size: int = 12, max_steps: int = 80, obs_size: int = 64, seed: int = 0) -> None:
        self.map_size = map_size
        self.max_steps = max_steps
        self.obs_size = obs_size
        self.rng = np.random.default_rng(seed)
        self.grid = np.zeros((map_size, map_size), dtype=np.int32)
        self.px = map_size / 2.0
        self.py = map_size / 2.0
        self.yaw = 0.0
        self.steps = 0
        self.score = 0.0
        self.wood_mined = 0
        self.diamond_mined = 0
        self.last_swing = 0
        self.reset(seed=seed)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        m = self.map_size
        self.grid = np.zeros((m, m), dtype=np.int32)
        self.grid[0, :] = STONE
        self.grid[-1, :] = STONE
        self.grid[:, 0] = STONE
        self.grid[:, -1] = STONE

        # Spawn player near center with clear 3x3 safety pad
        self.px = m / 2.0 + 0.0
        self.py = m / 2.0 + 0.0
        self.yaw = float(self.rng.uniform(0.0, 2.0 * math.pi))
        cx, cy = int(self.px), int(self.py)

        # Place stone pillars, oak trees (wood), diamond ore, and lava pools
        candidates = [
            (r, c)
            for r in range(1, m - 1)
            for c in range(1, m - 1)
            if abs(r - cy) > 1 or abs(c - cx) > 1
        ]
        self.rng.shuffle(candidates)
        ptr = 0
        for block_type, count in [(DIAMOND, 3), (WOOD, 9), (LAVA, 4), (STONE, 5)]:
            for _ in range(count):
                if ptr >= len(candidates):
                    break
                rr, cc = candidates[ptr]
                ptr += 1
                self.grid[rr, cc] = block_type

        self.steps = 0
        self.score = 0.0
        self.wood_mined = 0
        self.diamond_mined = 0
        self.last_swing = 0
        return self.render_rgb(self.obs_size)

    def _ray_target_cell(self, max_dist: float = 2.15) -> Optional[Tuple[int, int, int]]:
        """Check which mineable block is directly under the crosshair within reach."""
        dx, dy = math.cos(self.yaw), math.sin(self.yaw)
        for step_d in np.linspace(0.35, max_dist, 16):
            tx = int(self.px + dx * step_d)
            ty = int(self.py + dy * step_d)
            if 0 <= ty < self.map_size and 0 <= tx < self.map_size:
                blk = int(self.grid[ty, tx])
                if blk in (STONE, WOOD, DIAMOND):
                    return (ty, tx, blk)
        return None

    def _try_move(self, dx: float, dy: float) -> float:
        nx, ny = self.px + dx, self.py + dy
        margin = 0.22
        # Check solid wall/tree/ore collision
        for ox in (-margin, margin):
            for oy in (-margin, margin):
                gx, gy = int(nx + ox), int(ny + oy)
                if not (0 <= gy < self.map_size and 0 <= gx < self.map_size):
                    return -0.02
                blk = int(self.grid[gy, gx])
                if blk in (STONE, WOOD, DIAMOND):
                    return -0.02
        # Check lava hazard
        blk_c = int(self.grid[int(ny), int(nx)])
        if blk_c == LAVA:
            return -1.5
        self.px, self.py = nx, ny
        return 0.0

    def step(self, action: int) -> GameStepResult:
        self.steps += 1
        self.last_swing = 0
        reward = -0.01  # tiny time cost encourages efficient foraging
        turn_rad = math.radians(20.0)
        fx, fy = math.cos(self.yaw), math.sin(self.yaw)
        rx, ry = -fy, fx

        if action == 0:    # TURN_LEFT
            self.yaw = (self.yaw - turn_rad) % (2.0 * math.pi)
        elif action == 1:  # TURN_RIGHT
            self.yaw = (self.yaw + turn_rad) % (2.0 * math.pi)
        elif action == 2:  # MOVE_FORWARD
            reward += self._try_move(fx * 0.42, fy * 0.42)
        elif action == 3:  # STRAFE_LEFT
            reward += self._try_move(-rx * 0.35, -ry * 0.35)
        elif action == 4:  # STRAFE_RIGHT
            reward += self._try_move(rx * 0.35, ry * 0.35)
        elif action == 5:  # CHOP_ATTACK
            self.last_swing = 1
            hit = self._ray_target_cell(max_dist=2.15)
            if hit is not None:
                ty, tx, blk = hit
                if blk == WOOD:
                    self.grid[ty, tx] = AIR
                    self.wood_mined += 1
                    reward += 1.5
                elif blk == DIAMOND:
                    self.grid[ty, tx] = AIR
                    self.diamond_mined += 1
                    reward += 3.5
                else:
                    reward -= 0.04
            else:
                reward -= 0.03
        elif action == 6:  # SPRINT_FORWARD
            reward += self._try_move(fx * 0.62, fy * 0.62)
        else:              # MOVE_BACK
            reward += self._try_move(-fx * 0.32, -fy * 0.32)

        self.score += reward
        remaining = int(((self.grid == WOOD) | (self.grid == DIAMOND)).sum())
        done = self.steps >= self.max_steps or remaining == 0
        return GameStepResult(
            obs_rgb=self.render_rgb(self.obs_size),
            reward=float(reward),
            done=done,
            info={
                "score": round(self.score, 2),
                "wood": self.wood_mined,
                "diamond": self.diamond_mined,
                "remaining": remaining,
            },
        )

    def render_rgb(self, size: int = 64, draw_minimap: bool = True) -> np.ndarray:
        """Vectorized 3D first-person raycasted voxel view (sky, grass, shaded oak/diamond/stone, lava, HUD)."""
        w = h = size
        img = np.zeros((h, w, 3), dtype=np.uint8)
        half = h // 2

        # 1. Sky gradient (crisp Minecraft daylight sky) + grass floor
        yy_top = np.linspace(0.0, 1.0, half, dtype=np.float32)[:, None, None]
        sky = np.array([115, 178, 250], dtype=np.float32) * (1.0 - yy_top) + np.array([196, 224, 255], dtype=np.float32) * yy_top
        img[:half] = np.clip(sky, 0, 255).astype(np.uint8)

        yy_bot = np.linspace(0.0, 1.0, h - half, dtype=np.float32)[:, None, None]
        grass = np.array([92, 138, 68], dtype=np.float32) * (1.0 - yy_bot) + np.array([116, 168, 82], dtype=np.float32) * yy_bot
        img[half:] = np.clip(grass, 0, 255).astype(np.uint8)

        # 2. Vectorized raycasting across all horizontal columns!
        fov = math.radians(68.0)
        cam_x = np.linspace(-1.0, 1.0, w, dtype=np.float32)
        ray_ang = self.yaw + cam_x * (fov * 0.5)
        rdx = np.cos(ray_ang)
        rdy = np.sin(ray_ang)

        # Floor lava projection (fast vectorized depth-plane check for lower half!)
        row_dist = (0.5 * h) / np.maximum(1.0, np.arange(1, h - half + 1, dtype=np.float32))  # (half,)
        fx_mat = self.px + row_dist[:, None] * rdx[None, :]
        fy_mat = self.py + row_dist[:, None] * rdy[None, :]
        gx_f = np.clip(fx_mat.astype(np.int32), 0, self.map_size - 1)
        gy_f = np.clip(fy_mat.astype(np.int32), 0, self.map_size - 1)
        is_lava = self.grid[gy_f, gx_f] == LAVA
        # Subtle pixel-checker texture on grass & glowing orange lava
        chk = (((fx_mat * 4).astype(np.int32) + (fy_mat * 4).astype(np.int32)) & 1).astype(np.float32)
        bot_view = img[half:].astype(np.float32)
        bot_view *= (0.94 + 0.08 * chk[..., None])
        bot_view[is_lava] = np.where(chk[is_lava, None] > 0.5, np.array([250, 118, 32]), np.array([224, 68, 18]))
        img[half:] = np.clip(bot_view, 0, 255).astype(np.uint8)

        # 3. Exact DDA raycasting per column for laser-straight 3D Minecraft voxel edges!
        for col in range(w):
            dx = float(rdx[col])
            dy = float(rdy[col])
            map_x = int(self.px)
            map_y = int(self.py)
            ddx = abs(1.0 / dx) if abs(dx) > 1e-6 else 1e6
            ddy = abs(1.0 / dy) if abs(dy) > 1e-6 else 1e6
            if dx < 0:
                step_x, side_dx = -1, (self.px - map_x) * ddx
            else:
                step_x, side_dx = 1, (map_x + 1.0 - self.px) * ddx
            if dy < 0:
                step_y, side_dy = -1, (self.py - map_y) * ddy
            else:
                step_y, side_dy = 1, (map_y + 1.0 - self.py) * ddy

            hit_blk = AIR
            side = 0
            for _ in range(self.map_size * 2):
                if side_dx < side_dy:
                    side_dx += ddx
                    map_x += step_x
                    side = 0
                else:
                    side_dy += ddy
                    map_y += step_y
                    side = 1
                if not (0 <= map_y < self.map_size and 0 <= map_x < self.map_size):
                    break
                blk = int(self.grid[map_y, map_x])
                if blk in (STONE, WOOD, DIAMOND):
                    hit_blk = blk
                    break

            if hit_blk == AIR:
                continue
            raw_d = (side_dx - ddx) if side == 0 else (side_dy - ddy)
            perp_d = max(0.18, raw_d * math.cos(float(ray_ang[col] - self.yaw)))
            wall_x = (self.py + raw_d * dy) if side == 0 else (self.px + raw_d * dx)
            u_tex = wall_x - math.floor(wall_x)
            is_ns = side == 1
            blk = hit_blk
            shade = (0.82 if is_ns else 1.0) * max(0.32, 1.0 - perp_d / 13.5)

            line_h = int(h / perp_d)
            y0 = max(0, half - line_h // 2)
            y1 = min(h, half + line_h // 2)
            if y1 <= y0:
                continue

            if blk == STONE:
                base_c = np.array([138, 144, 152], dtype=np.float32)
                stripe = 0.92 if int(u_tex * 4) % 2 == 0 else 1.05
                img[y0:y1, col] = np.clip(base_c * shade * stripe, 0, 255).astype(np.uint8)
            elif blk == WOOD:
                # Top 36% lush oak leaf canopy, lower 64% textured oak bark trunk!
                split_y = y0 + int((y1 - y0) * 0.36)
                leaf_c = np.array([56, 142, 60], dtype=np.float32) * (0.90 if int(u_tex * 6) % 2 == 0 else 1.08)
                bark_c = np.array([138, 96, 58], dtype=np.float32) * (0.85 if int(u_tex * 8) % 2 == 0 else 1.08)
                if split_y > y0:
                    img[y0:split_y, col] = np.clip(leaf_c * shade, 0, 255).astype(np.uint8)
                if y1 > split_y:
                    img[split_y:y1, col] = np.clip(bark_c * shade, 0, 255).astype(np.uint8)
            elif blk == DIAMOND:
                # Stone block with sparkling bright cyan diamond veins!
                base_c = np.array([112, 122, 134], dtype=np.float32) * shade
                col_px = np.broadcast_to(base_c, (y1 - y0, 3)).copy()
                # Sparkling cyan ore veins in mid-band
                if 0.22 < u_tex < 0.78:
                    v_span = np.linspace(0.0, 1.0, y1 - y0)
                    ore_mask = ((v_span > 0.25) & (v_span < 0.45)) | ((v_span > 0.58) & (v_span < 0.76))
                    col_px[ore_mask] = np.clip(np.array([42, 224, 238], dtype=np.float32) * max(0.65, shade), 0, 255)
                img[y0:y1, col] = np.clip(col_px, 0, 255).astype(np.uint8)

        # 4. Crisp center crosshair + Minecraft pickaxe/hand in bottom-right corner
        c = w // 2
        cr = max(2, w // 24)
        img[c - cr : c + cr + 1, c] = (248, 250, 255)
        img[c, c - cr : c + cr + 1] = (248, 250, 255)

        # Wooden/diamond pickaxe handle & head (visibly swings forward when CHOP_ATTACK!)
        sw = int(w * 0.08) if self.last_swing else 0
        x_p0, y_p0 = int(w * 0.74) - sw, int(h * 0.74) - sw
        x_p1, y_p1 = int(w * 0.95) - sw, int(h * 0.98)
        cv2.line(img, (x_p1, y_p1), (x_p0, y_p0), (146, 98, 54), max(2, w // 20))
        cv2.line(img, (x_p0 - w // 12, y_p0 + h // 22), (x_p0 + w // 12, y_p0 - h // 18), (48, 206, 228), max(2, w // 18))

        # 5. Authentic Minecraft Compass / Voxel Minimap HUD in top-right corner (100% pure RGB pixels!)
        if draw_minimap:
            m_cell = max(1, w // 48)
            msz = self.map_size * m_cell
            mx0, my0 = w - msz - max(2, w // 32), max(2, h // 32)
            # Subtle white frame around minimap
            img[my0 - 1 : my0 + msz + 1, mx0 - 1 : mx0 + msz + 1] = (240, 244, 248)
            cmap = {
                AIR: (186, 214, 168),
                STONE: (126, 132, 140),
                WOOD: (126, 86, 48),
                DIAMOND: (26, 210, 232),
                LAVA: (242, 92, 24),
            }
            for r in range(self.map_size):
                for c in range(self.map_size):
                    col_m = cmap[int(self.grid[r, c])]
                    img[my0 + r * m_cell : my0 + (r + 1) * m_cell, mx0 + c * m_cell : mx0 + (c + 1) * m_cell] = col_m
            # Player cobalt marker + facing tip pixel on minimap
            pr_m = min(self.map_size - 1, max(0, int(self.py)))
            pc_m = min(self.map_size - 1, max(0, int(self.px)))
            img[my0 + pr_m * m_cell : my0 + (pr_m + 1) * m_cell, mx0 + pc_m * m_cell : mx0 + (pc_m + 1) * m_cell] = (26, 115, 232)
            fr_m = min(self.map_size - 1, max(0, int(self.py + math.sin(self.yaw) * 1.1)))
            fc_m = min(self.map_size - 1, max(0, int(self.px + math.cos(self.yaw) * 1.1)))
            img[my0 + fr_m * m_cell : my0 + (fr_m + 1) * m_cell, mx0 + fc_m * m_cell : mx0 + (fc_m + 1) * m_cell] = (255, 255, 255)

        return img

    def heuristic_expert_action(self) -> int:
        """Fast BFS + camera-alignment Minecraft miner expert for clean demonstration collection."""
        hit = self._ray_target_cell(max_dist=2.15)
        if hit is not None and hit[2] in (WOOD, DIAMOND):
            return 5  # CHOP_ATTACK!

        # Find highest-value reachable target (prioritize DIAMOND > WOOD by distance)
        targets = []
        for r in range(1, self.map_size - 1):
            for c in range(1, self.map_size - 1):
                blk = int(self.grid[r, c])
                if blk in (WOOD, DIAMOND):
                    dist = math.hypot((c + 0.5) - self.px, (r + 0.5) - self.py)
                    prio = dist - (2.2 if blk == DIAMOND else 0.0)
                    targets.append((prio, r, c))
        if not targets:
            return 2
        targets.sort()
        _, tr, tc = targets[0]

        # Compute BFS next waypoint avoiding STONE/WOOD/DIAMOND/LAVA
        sr, sc = int(self.py), int(self.px)
        q = deque([(sr, sc, None)])
        seen = {(sr, sc)}
        wp = (tr + 0.5, tc + 0.5)
        while q:
            r, c, first = q.popleft()
            if abs(r - tr) + abs(c - tc) == 1:
                if first is not None:
                    wp = (first[1] + 0.5, first[0] + 0.5)
                break
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if (nr, nc) in seen or not (1 <= nr < self.map_size - 1 and 1 <= nc < self.map_size - 1):
                    continue
                if self.grid[nr, nc] == AIR:
                    seen.add((nr, nc))
                    q.append((nr, nc, (nr, nc) if first is None else first))

        # Aim toward target if adjacent, else toward next BFS waypoint
        if math.hypot((tc + 0.5) - self.px, (tr + 0.5) - self.py) < 2.2:
            aim_x, aim_y = tc + 0.5, tr + 0.5
        else:
            aim_x, aim_y = wp

        des_yaw = math.atan2(aim_y - self.py, aim_x - self.px)
        diff = (des_yaw - self.yaw + math.pi) % (2.0 * math.pi) - math.pi
        if diff < -math.radians(15.0):
            return 0  # TURN_LEFT
        if diff > math.radians(15.0):
            return 1  # TURN_RIGHT
        return 6 if math.hypot(aim_x - self.px, aim_y - self.py) > 1.8 else 2
