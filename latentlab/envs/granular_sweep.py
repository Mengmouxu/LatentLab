"""Multi-Particle Deformable / Granular Pile Sweeping Probe (`GranularSweepEnv`).

Inspired by DINO-WM / RoboPack granular manipulation: 10 colliding particles must be swept
into a target circular bin (`>= 80%` capture) by a continuous 2D circular sweeper.
Exposes why single-object rigid-body Classical Control (CV + Centroid-PD / Rigid-MPPI) breaks
on high-DOF multi-body splitting piles while spatial-patch JEPA models density fields naturally.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np

from latentlab.envs.pusht import ContinuousStepResult


class GranularSweepEnv:
    """Continuous (dx, dy) sweeping of 10 colliding granular pucks into a target bin."""

    name = "granular_sweep"
    action_dim = 2
    N_PARTICLES = 8
    PARTICLE_R = 0.032
    SWEEPER_R = 0.070
    BIN_R = 0.168

    def __init__(
        self,
        max_steps: int = 85,
        obs_size: int = 64,
        n_debris: int = 0,
        n_particles: int = 8,
        seed: int = 0,
    ) -> None:
        self.max_steps = max_steps
        self.obs_size = obs_size
        self.n_debris = n_debris
        self.n_particles = int(n_particles)
        self.rng = np.random.default_rng(seed)
        self.sx = 0.5
        self.sy = 0.8
        self.gx = 0.5
        self.gy = 0.25
        self.p_pos = np.zeros((self.n_particles, 2), dtype=np.float32)
        self.deb_pos = np.zeros((0, 2), dtype=np.float32)
        self.deb_vel = np.zeros((0, 2), dtype=np.float32)
        self.active_target_idx = 0
        self.steps = 0
        self.reset(seed=seed)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.gx = float(self.rng.uniform(0.26, 0.74))
        self.gy = float(self.rng.uniform(0.22, 0.36))

        cx = float(self.rng.uniform(0.28, 0.72))
        cy = float(self.rng.uniform(0.54, 0.70))
        if math.hypot(cx - self.gx, cy - self.gy) < 0.22:
            cy = 0.68

        # Scatter granular pucks in a wide cluster (naive centroid push spills flanks!)
        angles = np.linspace(0.0, 2.0 * math.pi, self.n_particles, endpoint=False) + float(self.rng.uniform(0, 3.14))
        radii = self.rng.uniform(0.035, 0.125, size=(self.n_particles,))
        self.p_pos = np.stack([cx + radii * np.cos(angles), cy + radii * np.sin(angles)], axis=-1).astype(np.float32)
        self.p_pos = np.clip(self.p_pos, 0.12, 0.88)
        self._relax_particles(iters=3)
        self.active_target_idx = 0

        ang_s = float(self.rng.uniform(0.0, 2.0 * math.pi))
        self.sx = float(np.clip(cx + 0.20 * math.cos(ang_s), 0.10, 0.90))
        self.sy = float(np.clip(cy + 0.20 * math.sin(ang_s), 0.10, 0.90))

        if self.n_debris > 0:
            self.deb_pos = self.rng.uniform(0.10, 0.90, size=(self.n_debris, 2)).astype(np.float32)
            da = self.rng.uniform(0.0, 2.0 * math.pi, size=(self.n_debris,))
            ds = self.rng.uniform(0.06, 0.095, size=(self.n_debris,))
            self.deb_vel = np.stack([ds * np.cos(da), ds * np.sin(da)], axis=-1).astype(np.float32)
        self.steps = 0
        return self.render_rgb(self.obs_size)

    def _relax_particles(self, iters: int = 2) -> None:
        min_d = 2.05 * self.PARTICLE_R
        for _ in range(iters):
            diff = self.p_pos[:, None, :] - self.p_pos[None, :, :]  # (N, N, 2)
            dist = np.linalg.norm(diff, axis=-1) + np.eye(self.n_particles, dtype=np.float32) * 10.0
            overlap = np.maximum(0.0, min_d - dist)
            if float(overlap.max()) <= 1e-6:
                break
            unit = diff / np.maximum(dist[:, :, None], 1e-5)
            disp = 0.45 * (overlap[:, :, None] * unit).sum(axis=1)
            self.p_pos = np.clip(self.p_pos + disp, 0.08, 0.92)

    def pile_metrics(self) -> Tuple[float, float, bool]:
        dists = np.hypot(self.p_pos[:, 0] - self.gx, self.p_pos[:, 1] - self.gy)
        in_bin = float(np.mean(dists <= self.BIN_R))
        mean_d = float(np.mean(dists))
        success = in_bin >= 0.75  # >= 6 out of 8 particles swept inside target zone!
        return in_bin, mean_d, success

    def step(self, action: np.ndarray | Tuple[float, float]) -> ContinuousStepResult:
        self.steps += 1
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        ax = float(np.clip(a[0], -1.0, 1.0))
        ay = float(np.clip(a[1], -1.0, 1.0))

        n_sub = 4
        min_sd = self.SWEEPER_R + self.PARTICLE_R
        for _ in range(n_sub):
            self.sx = float(np.clip(self.sx + (0.078 / n_sub) * ax, 0.07, 0.93))
            self.sy = float(np.clip(self.sy + (0.078 / n_sub) * ay, 0.07, 0.93))

            # Sweeper-to-particle impulse with lateral slip
            dx = self.p_pos[:, 0] - self.sx
            dy = self.p_pos[:, 1] - self.sy
            dist = np.hypot(dx, dy)
            hit = dist < min_sd
            if np.any(hit):
                safe_d = np.maximum(dist[hit], 1e-5)
                pen = min_sd - safe_d
                nx = dx[hit] / safe_d
                ny = dy[hit] / safe_d
                self.p_pos[hit, 0] = np.clip(self.p_pos[hit, 0] + 0.92 * pen * nx, 0.08, 0.92)
                self.p_pos[hit, 1] = np.clip(self.p_pos[hit, 1] + 0.92 * pen * ny, 0.08, 0.92)
            self._relax_particles(iters=2)

        if self.n_debris > 0:
            self.deb_pos += self.deb_vel
            for k in range(self.n_debris):
                for d in range(2):
                    if self.deb_pos[k, d] < 0.07:
                        self.deb_pos[k, d] = 0.07
                        self.deb_vel[k, d] = abs(self.deb_vel[k, d])
                    elif self.deb_pos[k, d] > 0.93:
                        self.deb_pos[k, d] = 0.93
                        self.deb_vel[k, d] = -abs(self.deb_vel[k, d])

        in_bin, mean_d, success = self.pile_metrics()
        reward = in_bin * 1.2 + max(0.0, 1.0 - mean_d / 0.55) * 0.5
        if success:
            reward += 4.0
        done = success or (self.steps >= self.max_steps)
        info: Dict = {
            "in_bin_frac": round(in_bin, 3),
            "coverage": round(in_bin, 3),
            "mean_pile_dist": round(mean_d, 4),
            "success": success,
        }
        return ContinuousStepResult(obs_rgb=self.render_rgb(self.obs_size), reward=float(reward), done=done, info=info)

    def heuristic_expert_action(self) -> np.ndarray:
        """Markovian nearest-straggler flank-herding demonstrator (100% visually observable from RGB!)."""
        dists = np.hypot(self.p_pos[:, 0] - self.gx, self.p_pos[:, 1] - self.gy)
        outside = np.where(dists > self.BIN_R * 0.75)[0]
        if len(outside) > 0:
            ds = np.hypot(self.p_pos[outside, 0] - self.sx, self.p_pos[outside, 1] - self.sy)
            self.active_target_idx = int(outside[np.argmin(ds)])
        else:
            self.active_target_idx = int(np.argmax(dists))
        idx = self.active_target_idx
        px_t, py_t = float(self.p_pos[idx, 0]), float(self.p_pos[idx, 1])

        to_gx, to_gy = self.gx - px_t, self.gy - py_t
        dg = max(1e-5, math.hypot(to_gx, to_gy))
        ux, uy = to_gx / dg, to_gy / dg
        behind_x = px_t - 0.095 * ux
        behind_y = py_t - 0.095 * uy

        rel_x, rel_y = self.sx - px_t, self.sy - py_t
        proj = rel_x * ux + rel_y * uy
        perp_x, perp_y = -uy, ux
        lat_err = abs((self.sx - behind_x) * perp_x + (self.sy - behind_y) * perp_y)

        if proj > -0.025 or lat_err > 0.060:
            if proj > 0.0:
                sgn = 1.0 if (rel_x * perp_x + rel_y * perp_y) >= 0.0 else -1.0
                tx = (px_t + 0.145 * sgn * perp_x - 0.075 * ux) - self.sx
                ty = (py_t + 0.145 * sgn * perp_y - 0.075 * uy) - self.sy
            else:
                tx, ty = behind_x - self.sx, behind_y - self.sy
        else:
            tx = (px_t + 0.065 * ux) - self.sx
            ty = (py_t + 0.065 * uy) - self.sy

        n = max(1e-5, math.hypot(tx, ty))
        s = min(1.0, n / 0.078)
        return np.array([s * tx / n, s * ty / n], dtype=np.float32)

    def state_vector(self) -> np.ndarray:
        c_mean = self.p_pos.mean(axis=0)
        c_std = self.p_pos.std(axis=0)
        in_b, _, _ = self.pile_metrics()
        return np.array(
            [self.sx, self.sy, float(c_mean[0]), float(c_mean[1]), float(c_std[0]), float(c_std[1]), self.gx, self.gy, in_b],
            dtype=np.float32,
        )

    @staticmethod
    def _stamp_disk(img: np.ndarray, cx: float, cy: float, radius: float, color: Tuple[int, int, int]) -> None:
        size = img.shape[0]
        r_px = int(math.ceil(radius * size)) + 1
        px = int(cx * size)
        py = int(cy * size)
        x0, x1 = max(0, px - r_px), min(size, px + r_px + 1)
        y0, y1 = max(0, py - r_px), min(size, py + r_px + 1)
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1]
        m = ((xx + 0.5) / size - cx) ** 2 + ((yy + 0.5) / size - cy) ** 2 <= radius**2
        img[y0:y1, x0:x1][m] = color

    def render_rgb(self, size: int = 64) -> np.ndarray:
        img = np.full((size, size, 3), (248, 249, 250), dtype=np.uint8)
        self._stamp_disk(img, self.gx, self.gy, self.BIN_R, (24, 128, 56))
        self._stamp_disk(img, self.gx, self.gy, self.BIN_R - 0.018, (224, 242, 229))

        if self.n_debris > 0:
            for k in range(self.n_debris):
                col = (34, 120, 224) if (k % 2 == 0) else (227, 116, 0)
                self._stamp_disk(img, float(self.deb_pos[k, 0]), float(self.deb_pos[k, 1]), self.PARTICLE_R * 1.05, col)

        for i in range(self.n_particles):
            self._stamp_disk(img, float(self.p_pos[i, 0]), float(self.p_pos[i, 1]), self.PARTICLE_R, (26, 115, 232))

        self._stamp_disk(img, self.sx, self.sy, self.SWEEPER_R, (32, 33, 36))
        self._stamp_disk(img, self.sx, self.sy, self.SWEEPER_R * 0.36, (255, 255, 255))
        return img

    def render_goal_rgb(self, size: int = 64) -> np.ndarray:
        saved_p = self.p_pos.copy()
        saved_s = (self.sx, self.sy)
        saved_nd = self.n_debris
        self.n_debris = 0
        angs = np.linspace(0.0, 2.0 * math.pi, self.n_particles, endpoint=False)
        self.p_pos[:, 0] = self.gx + 0.065 * np.cos(angs)
        self.p_pos[:, 1] = self.gy + 0.065 * np.sin(angs)
        self.sx = float(np.clip(self.gx, 0.12, 0.88))
        self.sy = float(np.clip(self.gy + self.BIN_R + 0.06, 0.12, 0.88))
        rgb = self.render_rgb(size)
        self.n_debris = saved_nd
        self.p_pos = saved_p
        self.sx, self.sy = saved_s
        return rgb
